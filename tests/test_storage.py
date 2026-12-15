from UI.storage import write_csv, read_csv
import os

def test_storage():
    """
    test the storage system
    """
    points = [
        (0, 0, 0),
        (0, 1, 1),
        (1, 0, 1),
        (1, 1, 0)
    ]
    
    #write the file
    write_csv("test.csv", points)
    
    #read the file
    new_points = read_csv("test.csv", [0, 1])
    
    #remove the file
    if os.path.exists("test.csv"):
        os.remove("test.csv")
    
    #check save and load accuracy
    for i in range(len(points)):
        if points[i] != new_points[i]:
            assert False
    
    assert True
    
    